/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Mon Sep  1 21:26:00 2025
/////////////////////////////////////////////////////////////


module mult_6x6_seq ( clk, in, w, out );
  input [5:0] in;
  input [5:0] w;
  output [11:0] out;
  input clk;
  wire   n125, n126, n127, n128, n129, n130, n131, n132, n133, n134, n135,
         n136, n137, n138, n139, n140, n141, n142, n143, n144, \out[0] , n146,
         n147, n148, n149, n150, n151, n152, n153, n154, n155, n156, n157,
         n158, n159, n160, n161, n162, n163, n164, n165, n166, n167, n168,
         n169, n170, n171, n172, n173, n174, n175, n176, n177, n178, n179,
         n180, n181, n182, n183, n184, n185, n186, n187, n188, n189, n190,
         n191, n192, n193, n194, n195, n196, n197, n198, n199, n200, n201,
         n202, n203, n204, n205, n206, n207, n208, n209, n210, n211, n212,
         n213, n214, n215, n216, n217, n218, n219, n220, n221, n222, n223,
         n224, n225, n226, n227, n228, n229, n230, n231, n232, n233, n234,
         n235, n236, n237, n238, n239, n240, n241, n242, n243, n244, n245,
         n246, n247, n248, n249, n250, n251, n252, n253, n254, n255, n256,
         n257, n258, n259, n260;
  wire   [5:0] in_reg;
  wire   [5:0] w_reg;
  assign out[3] = \out[0] ;
  assign out[2] = \out[0] ;
  assign out[1] = \out[0] ;
  assign out[0] = \out[0] ;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n140), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n139), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n138), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n137), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n136), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[0]  ( .D(n135), .CLK(clk), .QN(in_reg[0])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n134), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n132), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n131), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n130), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n129), .CLK(clk), .QN(w_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n128), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n127), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n142), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n141), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n126), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n143), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n125), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n144), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n133), .CLK(clk), .QN(w_reg[4]) );
  TIELOx1_ASAP7_75t_R U148 ( .L(\out[0] ) );
  OAI22xp33_ASAP7_75t_R U149 ( .A1(n193), .A2(n166), .B1(n207), .B2(n165), .Y(
        n203) );
  AOI22xp33_ASAP7_75t_R U150 ( .A1(w_reg[4]), .A2(in_reg[2]), .B1(w_reg[3]), 
        .B2(in_reg[3]), .Y(n168) );
  OAI21xp33_ASAP7_75t_R U151 ( .A1(n170), .A2(n204), .B(n169), .Y(n210) );
  OAI21xp33_ASAP7_75t_R U152 ( .A1(n168), .A2(n204), .B(n167), .Y(n169) );
  AOI21xp33_ASAP7_75t_R U153 ( .A1(n215), .A2(n216), .B(n213), .Y(n205) );
  AOI22xp33_ASAP7_75t_R U154 ( .A1(w_reg[4]), .A2(in_reg[4]), .B1(in_reg[5]), 
        .B2(w_reg[3]), .Y(n192) );
  OAI21xp33_ASAP7_75t_R U155 ( .A1(n194), .A2(n192), .B(n193), .Y(n191) );
  OAI21xp33_ASAP7_75t_R U156 ( .A1(n163), .A2(n161), .B(n162), .Y(n160) );
  AOI22xp33_ASAP7_75t_R U157 ( .A1(in_reg[5]), .A2(w_reg[1]), .B1(in_reg[4]), 
        .B2(w_reg[2]), .Y(n155) );
  AOI21xp33_ASAP7_75t_R U158 ( .A1(n186), .A2(n185), .B(n244), .Y(n196) );
  OAI21xp33_ASAP7_75t_R U159 ( .A1(n192), .A2(n193), .B(n190), .Y(n198) );
  AOI22xp33_ASAP7_75t_R U160 ( .A1(in_reg[4]), .A2(w_reg[0]), .B1(in_reg[3]), 
        .B2(w_reg[1]), .Y(n151) );
  OAI21xp33_ASAP7_75t_R U161 ( .A1(n157), .A2(n149), .B(n150), .Y(n148) );
  OAI21xp33_ASAP7_75t_R U162 ( .A1(n238), .A2(n237), .B(n236), .Y(n246) );
  AOI21xp33_ASAP7_75t_R U163 ( .A1(n237), .A2(n238), .B(n240), .Y(n236) );
  OAI21xp33_ASAP7_75t_R U164 ( .A1(n154), .A2(n153), .B(n257), .Y(n144) );
  INVxp33_ASAP7_75t_R U165 ( .A(w[4]), .Y(n133) );
  INVxp33_ASAP7_75t_R U166 ( .A(in[2]), .Y(n137) );
  INVxp33_ASAP7_75t_R U167 ( .A(in[1]), .Y(n136) );
  INVxp33_ASAP7_75t_R U168 ( .A(w[0]), .Y(n129) );
  INVxp33_ASAP7_75t_R U169 ( .A(in[5]), .Y(n140) );
  INVxp33_ASAP7_75t_R U170 ( .A(in[4]), .Y(n139) );
  INVxp33_ASAP7_75t_R U171 ( .A(in[3]), .Y(n138) );
  INVxp33_ASAP7_75t_R U172 ( .A(w[5]), .Y(n134) );
  INVxp33_ASAP7_75t_R U173 ( .A(in[0]), .Y(n135) );
  INVxp33_ASAP7_75t_R U174 ( .A(w[2]), .Y(n131) );
  INVxp33_ASAP7_75t_R U175 ( .A(w[1]), .Y(n130) );
  INVxp33_ASAP7_75t_R U176 ( .A(w[3]), .Y(n132) );
  AND4x1_ASAP7_75t_R U177 ( .A(w_reg[4]), .B(in_reg[2]), .C(w_reg[2]), .D(
        in_reg[0]), .Y(n157) );
  NAND2xp33_ASAP7_75t_R U178 ( .A(w_reg[3]), .B(in_reg[1]), .Y(n166) );
  INVxp33_ASAP7_75t_R U179 ( .A(n166), .Y(n150) );
  NAND2xp33_ASAP7_75t_R U180 ( .A(in_reg[2]), .B(w_reg[2]), .Y(n147) );
  NAND2xp33_ASAP7_75t_R U181 ( .A(w_reg[4]), .B(in_reg[0]), .Y(n146) );
  NAND2xp33_ASAP7_75t_R U182 ( .A(n147), .B(n146), .Y(n158) );
  INVxp33_ASAP7_75t_R U183 ( .A(n158), .Y(n149) );
  OAI31xp33_ASAP7_75t_R U184 ( .A1(n157), .A2(n150), .A3(n149), .B(n148), .Y(
        n154) );
  NAND4xp25_ASAP7_75t_R U185 ( .A(in_reg[4]), .B(in_reg[3]), .C(w_reg[1]), .D(
        w_reg[0]), .Y(n177) );
  INVxp33_ASAP7_75t_R U186 ( .A(n177), .Y(n152) );
  NOR2xp33_ASAP7_75t_R U187 ( .A(n152), .B(n151), .Y(n153) );
  NAND2xp33_ASAP7_75t_R U188 ( .A(n154), .B(n153), .Y(n257) );
  NAND2xp33_ASAP7_75t_R U189 ( .A(in_reg[4]), .B(w_reg[1]), .Y(n216) );
  NAND2xp33_ASAP7_75t_R U190 ( .A(in_reg[5]), .B(w_reg[2]), .Y(n213) );
  NOR2xp33_ASAP7_75t_R U191 ( .A(n216), .B(n213), .Y(n156) );
  NOR2xp33_ASAP7_75t_R U192 ( .A(n156), .B(n155), .Y(n220) );
  AOI31xp33_ASAP7_75t_R U193 ( .A1(in_reg[1]), .A2(w_reg[3]), .A3(n158), .B(
        n157), .Y(n176) );
  AND4x1_ASAP7_75t_R U194 ( .A(w_reg[4]), .B(w_reg[3]), .C(in_reg[2]), .D(
        in_reg[1]), .Y(n163) );
  NAND2xp33_ASAP7_75t_R U195 ( .A(w_reg[5]), .B(in_reg[0]), .Y(n162) );
  NAND2xp33_ASAP7_75t_R U196 ( .A(w_reg[4]), .B(in_reg[1]), .Y(n165) );
  NAND2xp33_ASAP7_75t_R U197 ( .A(w_reg[3]), .B(in_reg[2]), .Y(n159) );
  NAND2xp33_ASAP7_75t_R U198 ( .A(n165), .B(n159), .Y(n164) );
  INVxp33_ASAP7_75t_R U199 ( .A(n164), .Y(n161) );
  OAI31xp33_ASAP7_75t_R U200 ( .A1(n163), .A2(n162), .A3(n161), .B(n160), .Y(
        n178) );
  MAJIxp5_ASAP7_75t_R U201 ( .A(n176), .B(n178), .C(n177), .Y(n218) );
  AOI31xp33_ASAP7_75t_R U202 ( .A1(w_reg[5]), .A2(in_reg[0]), .A3(n164), .B(
        n163), .Y(n212) );
  NAND2xp33_ASAP7_75t_R U203 ( .A(w_reg[5]), .B(in_reg[3]), .Y(n193) );
  NAND2xp33_ASAP7_75t_R U204 ( .A(w_reg[5]), .B(in_reg[2]), .Y(n207) );
  INVxp33_ASAP7_75t_R U205 ( .A(n203), .Y(n170) );
  AND4x1_ASAP7_75t_R U206 ( .A(w_reg[4]), .B(w_reg[3]), .C(in_reg[3]), .D(
        in_reg[2]), .Y(n204) );
  NAND2xp33_ASAP7_75t_R U207 ( .A(w_reg[5]), .B(in_reg[1]), .Y(n167) );
  INVxp33_ASAP7_75t_R U208 ( .A(n210), .Y(n174) );
  NAND2xp33_ASAP7_75t_R U209 ( .A(in_reg[5]), .B(w_reg[0]), .Y(n181) );
  NAND2xp33_ASAP7_75t_R U210 ( .A(n216), .B(n181), .Y(n172) );
  AND4x1_ASAP7_75t_R U211 ( .A(in_reg[5]), .B(in_reg[4]), .C(w_reg[1]), .D(
        w_reg[0]), .Y(n171) );
  AOI31xp33_ASAP7_75t_R U212 ( .A1(w_reg[2]), .A2(in_reg[3]), .A3(n172), .B(
        n171), .Y(n211) );
  INVxp33_ASAP7_75t_R U213 ( .A(n211), .Y(n173) );
  FAx1_ASAP7_75t_R U214 ( .A(n212), .B(n174), .CI(n173), .SN(n219) );
  INVxp33_ASAP7_75t_R U215 ( .A(n219), .Y(n175) );
  FAx1_ASAP7_75t_R U216 ( .A(n220), .B(n218), .CI(n175), .SN(n184) );
  INVxp33_ASAP7_75t_R U217 ( .A(n176), .Y(n179) );
  FAx1_ASAP7_75t_R U218 ( .A(n179), .B(n178), .CI(n177), .SN(n259) );
  INVxp33_ASAP7_75t_R U219 ( .A(n216), .Y(n182) );
  NAND2xp33_ASAP7_75t_R U220 ( .A(in_reg[3]), .B(w_reg[2]), .Y(n180) );
  FAx1_ASAP7_75t_R U221 ( .A(n182), .B(n181), .CI(n180), .SN(n258) );
  MAJIxp5_ASAP7_75t_R U222 ( .A(n259), .B(n258), .C(n257), .Y(n183) );
  NAND2xp33_ASAP7_75t_R U223 ( .A(n184), .B(n183), .Y(n255) );
  OAI21xp33_ASAP7_75t_R U224 ( .A1(n184), .A2(n183), .B(n255), .Y(n143) );
  AND4x1_ASAP7_75t_R U225 ( .A(w_reg[4]), .B(in_reg[5]), .C(in_reg[4]), .D(
        w_reg[5]), .Y(n244) );
  NAND2xp33_ASAP7_75t_R U226 ( .A(w_reg[4]), .B(in_reg[5]), .Y(n186) );
  NAND2xp33_ASAP7_75t_R U227 ( .A(in_reg[4]), .B(w_reg[5]), .Y(n185) );
  NAND4xp25_ASAP7_75t_R U228 ( .A(w_reg[4]), .B(in_reg[5]), .C(in_reg[4]), .D(
        w_reg[3]), .Y(n190) );
  NAND2xp33_ASAP7_75t_R U229 ( .A(n196), .B(n198), .Y(n189) );
  NAND2xp33_ASAP7_75t_R U230 ( .A(w_reg[4]), .B(in_reg[4]), .Y(n187) );
  NAND3xp33_ASAP7_75t_R U231 ( .A(w_reg[5]), .B(in_reg[5]), .C(n187), .Y(n188)
         );
  NOR2xp33_ASAP7_75t_R U232 ( .A(n189), .B(n188), .Y(n243) );
  XOR2xp5_ASAP7_75t_R U233 ( .A(n189), .B(n188), .Y(n241) );
  NAND2xp33_ASAP7_75t_R U234 ( .A(in_reg[4]), .B(w_reg[3]), .Y(n209) );
  NAND2xp33_ASAP7_75t_R U235 ( .A(w_reg[4]), .B(in_reg[3]), .Y(n208) );
  MAJIxp5_ASAP7_75t_R U236 ( .A(n209), .B(n208), .C(n207), .Y(n201) );
  INVxp33_ASAP7_75t_R U237 ( .A(n201), .Y(n195) );
  INVxp33_ASAP7_75t_R U238 ( .A(n190), .Y(n194) );
  OAI31xp33_ASAP7_75t_R U239 ( .A1(n194), .A2(n193), .A3(n192), .B(n191), .Y(
        n202) );
  NOR2xp33_ASAP7_75t_R U240 ( .A(n195), .B(n202), .Y(n200) );
  INVxp33_ASAP7_75t_R U241 ( .A(n196), .Y(n197) );
  HAxp5_ASAP7_75t_R U242 ( .A(n198), .B(n197), .SN(n199) );
  AND2x2_ASAP7_75t_R U243 ( .A(n200), .B(n199), .Y(n240) );
  AND2x2_ASAP7_75t_R U244 ( .A(n241), .B(n240), .Y(n242) );
  NOR2xp33_ASAP7_75t_R U245 ( .A(n200), .B(n199), .Y(n235) );
  HAxp5_ASAP7_75t_R U246 ( .A(n202), .B(n201), .SN(n206) );
  NOR2xp33_ASAP7_75t_R U247 ( .A(n204), .B(n203), .Y(n215) );
  NAND2xp33_ASAP7_75t_R U248 ( .A(n206), .B(n205), .Y(n234) );
  NOR2xp33_ASAP7_75t_R U249 ( .A(n235), .B(n234), .Y(n239) );
  HAxp5_ASAP7_75t_R U250 ( .A(n206), .B(n205), .SN(n229) );
  FAx1_ASAP7_75t_R U251 ( .A(n209), .B(n208), .CI(n207), .SN(n223) );
  MAJIxp5_ASAP7_75t_R U252 ( .A(n212), .B(n211), .C(n210), .Y(n221) );
  INVxp33_ASAP7_75t_R U253 ( .A(n213), .Y(n217) );
  NAND3xp33_ASAP7_75t_R U254 ( .A(n217), .B(n215), .C(n216), .Y(n214) );
  A2O1A1Ixp33_ASAP7_75t_R U255 ( .A1(n217), .A2(n216), .B(n215), .C(n214), .Y(
        n222) );
  MAJIxp5_ASAP7_75t_R U256 ( .A(n223), .B(n221), .C(n222), .Y(n230) );
  NOR2xp33_ASAP7_75t_R U257 ( .A(n229), .B(n230), .Y(n233) );
  MAJIxp5_ASAP7_75t_R U258 ( .A(n220), .B(n219), .C(n218), .Y(n227) );
  INVxp33_ASAP7_75t_R U259 ( .A(n221), .Y(n225) );
  INVxp33_ASAP7_75t_R U260 ( .A(n222), .Y(n224) );
  FAx1_ASAP7_75t_R U261 ( .A(n225), .B(n224), .CI(n223), .SN(n226) );
  NOR2xp33_ASAP7_75t_R U262 ( .A(n227), .B(n226), .Y(n228) );
  HAxp5_ASAP7_75t_R U263 ( .A(n227), .B(n226), .SN(n256) );
  NOR2xp33_ASAP7_75t_R U264 ( .A(n256), .B(n255), .Y(n254) );
  NOR2xp33_ASAP7_75t_R U265 ( .A(n228), .B(n254), .Y(n250) );
  INVxp33_ASAP7_75t_R U266 ( .A(n229), .Y(n232) );
  INVxp33_ASAP7_75t_R U267 ( .A(n230), .Y(n231) );
  HAxp5_ASAP7_75t_R U268 ( .A(n232), .B(n231), .SN(n249) );
  NOR2xp33_ASAP7_75t_R U269 ( .A(n250), .B(n249), .Y(n248) );
  NOR2xp33_ASAP7_75t_R U270 ( .A(n233), .B(n248), .Y(n247) );
  INVxp33_ASAP7_75t_R U271 ( .A(n234), .Y(n238) );
  INVxp33_ASAP7_75t_R U272 ( .A(n235), .Y(n237) );
  NOR2xp33_ASAP7_75t_R U273 ( .A(n247), .B(n246), .Y(n245) );
  NOR2xp33_ASAP7_75t_R U274 ( .A(n239), .B(n245), .Y(n253) );
  HAxp5_ASAP7_75t_R U275 ( .A(n241), .B(n240), .SN(n252) );
  NOR2xp33_ASAP7_75t_R U276 ( .A(n253), .B(n252), .Y(n251) );
  NOR4xp25_ASAP7_75t_R U277 ( .A(n244), .B(n243), .C(n242), .D(n251), .Y(n128)
         );
  AO21x1_ASAP7_75t_R U278 ( .A1(n247), .A2(n246), .B(n245), .Y(n142) );
  AO21x1_ASAP7_75t_R U279 ( .A1(n250), .A2(n249), .B(n248), .Y(n141) );
  AO21x1_ASAP7_75t_R U280 ( .A1(n253), .A2(n252), .B(n251), .Y(n127) );
  AO21x1_ASAP7_75t_R U281 ( .A1(n256), .A2(n255), .B(n254), .Y(n126) );
  INVxp33_ASAP7_75t_R U282 ( .A(n257), .Y(n260) );
  FAx1_ASAP7_75t_R U283 ( .A(n260), .B(n259), .CI(n258), .SN(n125) );
endmodule

