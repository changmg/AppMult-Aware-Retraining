/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Fri Aug 15 21:13:27 2025
/////////////////////////////////////////////////////////////


module mult_8x8_seq ( clk, in, w, out );
  input [7:0] in;
  input [7:0] w;
  output [15:0] out;
  input clk;
  wire   n119, n120, n121, n122, n123, n124, n125, n126, n127, n128, n129,
         n130, n131, n132, n133, n134, n135, n136, n137, n138, n139, n140,
         n141, n142, \out[0] , n144, n145, n146, n147, n148, n149, n150, n151,
         n152, n153, n154, n155, n156, n157, n158, n159, n160, n161, n162,
         n163, n164, n165, n166, n167, n168, n169, n170, n171, n172, n173,
         n174, n175, n176, n177, n178, n179, n180, n181, n182, n183, n184,
         n185, n186, n187, n188, n189, n190, n191, n192, n193, n194, n195,
         n196, n197, n198, n199, n200, n201, n202, n203, n204, n205, n206,
         n207, n208, n209, n210, n211, n212, n213, n214, n215, n216, n217,
         n218, n219, n220, n221, n222, n223, n224, n225, n226, n227, n228,
         n229, n230, n231, n232, n233, n234, n235, n236, n237, n238, n239,
         n240, n241, n242, n243, n244, n245, n246, n247, n248, n249, n250,
         n251, n252, n253, n254, n255, n256, n257, n258, n259, n260, n261,
         n262, n263, n264, n265;
  wire   [7:0] in_reg;
  wire   [7:0] w_reg;
  assign out[3] = \out[0] ;
  assign out[2] = \out[0] ;
  assign out[1] = \out[0] ;
  assign out[0] = \out[0] ;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[7]  ( .D(n136), .CLK(clk), .QN(in_reg[7])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n135), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n134), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n133), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n132), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n131), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[7]  ( .D(n130), .CLK(clk), .QN(w_reg[7]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n129), .CLK(clk), .QN(w_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n128), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n127), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n126), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n125), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[15]  ( .D(n124), .CLK(clk), .QN(out[15]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[14]  ( .D(n123), .CLK(clk), .QN(out[14]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n140), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n122), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n139), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n138), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n137), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n121), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n141), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n120), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n119), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n142), .CLK(clk), .QN(out[4]) );
  TIELOx1_ASAP7_75t_R U142 ( .L(\out[0] ) );
  AOI21xp33_ASAP7_75t_R U143 ( .A1(w_reg[7]), .A2(in_reg[2]), .B(n151), .Y(
        n188) );
  AOI22xp33_ASAP7_75t_R U144 ( .A1(in_reg[3]), .A2(w_reg[5]), .B1(w_reg[6]), 
        .B2(in_reg[2]), .Y(n147) );
  OAI21xp33_ASAP7_75t_R U145 ( .A1(n186), .A2(n185), .B(n193), .Y(n184) );
  AOI21xp33_ASAP7_75t_R U146 ( .A1(n183), .A2(n184), .B(n231), .Y(n230) );
  AOI22xp33_ASAP7_75t_R U147 ( .A1(in_reg[3]), .A2(w_reg[2]), .B1(in_reg[2]), 
        .B2(w_reg[3]), .Y(n264) );
  AOI22xp33_ASAP7_75t_R U148 ( .A1(n265), .A2(n236), .B1(n235), .B2(n234), .Y(
        n237) );
  OAI21xp33_ASAP7_75t_R U149 ( .A1(n230), .A2(n229), .B(n232), .Y(n123) );
  INVxp33_ASAP7_75t_R U150 ( .A(in[4]), .Y(n133) );
  INVxp33_ASAP7_75t_R U151 ( .A(in[3]), .Y(n132) );
  INVxp33_ASAP7_75t_R U152 ( .A(in[2]), .Y(n131) );
  INVxp33_ASAP7_75t_R U153 ( .A(in[7]), .Y(n136) );
  INVxp33_ASAP7_75t_R U154 ( .A(in[6]), .Y(n135) );
  INVxp33_ASAP7_75t_R U155 ( .A(in[5]), .Y(n134) );
  INVxp33_ASAP7_75t_R U156 ( .A(w[2]), .Y(n125) );
  INVxp33_ASAP7_75t_R U157 ( .A(w[3]), .Y(n126) );
  INVxp33_ASAP7_75t_R U158 ( .A(w[4]), .Y(n127) );
  INVxp33_ASAP7_75t_R U159 ( .A(w[7]), .Y(n130) );
  INVxp33_ASAP7_75t_R U160 ( .A(w[6]), .Y(n129) );
  INVxp33_ASAP7_75t_R U161 ( .A(w[5]), .Y(n128) );
  NAND2xp33_ASAP7_75t_R U162 ( .A(in_reg[2]), .B(w_reg[2]), .Y(n142) );
  INVxp33_ASAP7_75t_R U163 ( .A(w_reg[7]), .Y(n186) );
  INVxp33_ASAP7_75t_R U164 ( .A(w_reg[6]), .Y(n187) );
  OAI321xp33_ASAP7_75t_R U165 ( .A1(in_reg[2]), .A2(n186), .A3(n187), .B1(
        w_reg[7]), .B2(w_reg[6]), .C(in_reg[3]), .Y(n145) );
  NAND3xp33_ASAP7_75t_R U166 ( .A(n145), .B(in_reg[4]), .C(w_reg[6]), .Y(n144)
         );
  A2O1A1Ixp33_ASAP7_75t_R U167 ( .A1(w_reg[6]), .A2(in_reg[4]), .B(n145), .C(
        n144), .Y(n202) );
  NAND2xp33_ASAP7_75t_R U168 ( .A(in_reg[5]), .B(w_reg[5]), .Y(n199) );
  INVxp33_ASAP7_75t_R U169 ( .A(in_reg[3]), .Y(n191) );
  INVxp33_ASAP7_75t_R U170 ( .A(in_reg[2]), .Y(n173) );
  INVxp33_ASAP7_75t_R U171 ( .A(w_reg[5]), .Y(n150) );
  NOR4xp25_ASAP7_75t_R U172 ( .A(n191), .B(n187), .C(n173), .D(n150), .Y(n148)
         );
  INVxp33_ASAP7_75t_R U173 ( .A(in_reg[4]), .Y(n192) );
  NOR2xp33_ASAP7_75t_R U174 ( .A(n192), .B(n150), .Y(n153) );
  NOR2xp33_ASAP7_75t_R U175 ( .A(n186), .B(n173), .Y(n152) );
  NAND2xp33_ASAP7_75t_R U176 ( .A(in_reg[3]), .B(w_reg[6]), .Y(n151) );
  O2A1O1Ixp33_ASAP7_75t_R U177 ( .A1(n187), .A2(n191), .B(n152), .C(n188), .Y(
        n146) );
  MAJx2_ASAP7_75t_R U178 ( .A(n148), .B(n153), .C(n146), .Y(n200) );
  FAx1_ASAP7_75t_R U179 ( .A(n202), .B(n199), .CI(n200), .SN(n210) );
  NAND2xp33_ASAP7_75t_R U180 ( .A(in_reg[4]), .B(w_reg[4]), .Y(n160) );
  INVxp33_ASAP7_75t_R U181 ( .A(n160), .Y(n149) );
  NOR2xp33_ASAP7_75t_R U182 ( .A(n148), .B(n147), .Y(n161) );
  INVxp33_ASAP7_75t_R U183 ( .A(w_reg[4]), .Y(n174) );
  NOR4xp25_ASAP7_75t_R U184 ( .A(n191), .B(n173), .C(n150), .D(n174), .Y(n162)
         );
  MAJIxp5_ASAP7_75t_R U185 ( .A(n149), .B(n161), .C(n162), .Y(n156) );
  NOR2xp33_ASAP7_75t_R U186 ( .A(n173), .B(n150), .Y(n164) );
  NOR2xp33_ASAP7_75t_R U187 ( .A(n151), .B(n164), .Y(n155) );
  INVxp33_ASAP7_75t_R U188 ( .A(n152), .Y(n154) );
  FAx1_ASAP7_75t_R U189 ( .A(n155), .B(n154), .CI(n153), .SN(n159) );
  NAND2xp33_ASAP7_75t_R U190 ( .A(in_reg[5]), .B(w_reg[4]), .Y(n158) );
  MAJIxp5_ASAP7_75t_R U191 ( .A(n156), .B(n159), .C(n158), .Y(n208) );
  NAND2xp33_ASAP7_75t_R U192 ( .A(in_reg[6]), .B(w_reg[4]), .Y(n207) );
  FAx1_ASAP7_75t_R U193 ( .A(n210), .B(n208), .CI(n207), .SN(n218) );
  INVxp33_ASAP7_75t_R U194 ( .A(n218), .Y(n166) );
  INVxp33_ASAP7_75t_R U195 ( .A(n156), .Y(n157) );
  FAx1_ASAP7_75t_R U196 ( .A(n159), .B(n158), .CI(n157), .SN(n180) );
  NAND2xp33_ASAP7_75t_R U197 ( .A(in_reg[6]), .B(w_reg[3]), .Y(n178) );
  NAND2xp33_ASAP7_75t_R U198 ( .A(in_reg[5]), .B(w_reg[3]), .Y(n168) );
  INVxp33_ASAP7_75t_R U199 ( .A(n168), .Y(n165) );
  FAx1_ASAP7_75t_R U200 ( .A(n161), .B(n162), .CI(n160), .SN(n169) );
  NAND2xp33_ASAP7_75t_R U201 ( .A(in_reg[4]), .B(w_reg[3]), .Y(n176) );
  INVxp33_ASAP7_75t_R U202 ( .A(n162), .Y(n163) );
  A2O1A1Ixp33_ASAP7_75t_R U203 ( .A1(in_reg[3]), .A2(w_reg[4]), .B(n164), .C(
        n163), .Y(n175) );
  NAND4xp25_ASAP7_75t_R U204 ( .A(in_reg[3]), .B(in_reg[2]), .C(w_reg[4]), .D(
        w_reg[3]), .Y(n171) );
  MAJIxp5_ASAP7_75t_R U205 ( .A(n176), .B(n175), .C(n171), .Y(n167) );
  MAJIxp5_ASAP7_75t_R U206 ( .A(n165), .B(n169), .C(n167), .Y(n177) );
  MAJIxp5_ASAP7_75t_R U207 ( .A(n180), .B(n178), .C(n177), .Y(n217) );
  NAND2xp33_ASAP7_75t_R U208 ( .A(in_reg[7]), .B(w_reg[3]), .Y(n216) );
  FAx1_ASAP7_75t_R U209 ( .A(n166), .B(n217), .CI(n216), .SN(n182) );
  INVxp33_ASAP7_75t_R U210 ( .A(in_reg[7]), .Y(n183) );
  INVxp33_ASAP7_75t_R U211 ( .A(w_reg[2]), .Y(n170) );
  NOR2xp33_ASAP7_75t_R U212 ( .A(n183), .B(n170), .Y(n257) );
  INVxp33_ASAP7_75t_R U213 ( .A(in_reg[6]), .Y(n185) );
  NOR2xp33_ASAP7_75t_R U214 ( .A(n185), .B(n170), .Y(n263) );
  FAx1_ASAP7_75t_R U215 ( .A(n169), .B(n168), .CI(n167), .SN(n262) );
  NAND2xp33_ASAP7_75t_R U216 ( .A(in_reg[3]), .B(w_reg[3]), .Y(n172) );
  NOR2xp33_ASAP7_75t_R U217 ( .A(n172), .B(n142), .Y(n265) );
  NOR2xp33_ASAP7_75t_R U218 ( .A(n192), .B(n170), .Y(n238) );
  INVxp33_ASAP7_75t_R U219 ( .A(n171), .Y(n236) );
  O2A1O1Ixp33_ASAP7_75t_R U220 ( .A1(n174), .A2(n173), .B(n172), .C(n236), .Y(
        n235) );
  MAJIxp5_ASAP7_75t_R U221 ( .A(n265), .B(n238), .C(n235), .Y(n241) );
  FAx1_ASAP7_75t_R U222 ( .A(n236), .B(n176), .CI(n175), .SN(n239) );
  NAND2xp33_ASAP7_75t_R U223 ( .A(in_reg[5]), .B(w_reg[2]), .Y(n240) );
  MAJIxp5_ASAP7_75t_R U224 ( .A(n241), .B(n239), .C(n240), .Y(n261) );
  MAJIxp5_ASAP7_75t_R U225 ( .A(n263), .B(n262), .C(n261), .Y(n256) );
  INVxp33_ASAP7_75t_R U226 ( .A(n177), .Y(n179) );
  FAx1_ASAP7_75t_R U227 ( .A(n180), .B(n179), .CI(n178), .SN(n254) );
  MAJIxp5_ASAP7_75t_R U228 ( .A(n257), .B(n256), .C(n254), .Y(n181) );
  NAND2xp33_ASAP7_75t_R U229 ( .A(n182), .B(n181), .Y(n250) );
  OAI21xp33_ASAP7_75t_R U230 ( .A1(n182), .A2(n181), .B(n250), .Y(n138) );
  OAI31xp33_ASAP7_75t_R U231 ( .A1(in_reg[5]), .A2(in_reg[3]), .A3(in_reg[4]), 
        .B(w_reg[7]), .Y(n193) );
  NOR3xp33_ASAP7_75t_R U232 ( .A(n186), .B(n183), .C(n184), .Y(n231) );
  OAI21xp33_ASAP7_75t_R U233 ( .A1(n193), .A2(n185), .B(n184), .Y(n243) );
  OAI221xp5_ASAP7_75t_R U234 ( .A1(in_reg[3]), .A2(in_reg[4]), .B1(n191), .B2(
        n192), .C(w_reg[7]), .Y(n206) );
  NAND2xp33_ASAP7_75t_R U235 ( .A(in_reg[5]), .B(w_reg[6]), .Y(n204) );
  NOR2xp33_ASAP7_75t_R U236 ( .A(n186), .B(n191), .Y(n190) );
  NOR2xp33_ASAP7_75t_R U237 ( .A(n192), .B(n187), .Y(n189) );
  MAJIxp5_ASAP7_75t_R U238 ( .A(n190), .B(n189), .C(n188), .Y(n203) );
  MAJIxp5_ASAP7_75t_R U239 ( .A(n206), .B(n204), .C(n203), .Y(n197) );
  NAND2xp33_ASAP7_75t_R U240 ( .A(n192), .B(n191), .Y(n194) );
  AOI21xp33_ASAP7_75t_R U241 ( .A1(n194), .A2(in_reg[5]), .B(n193), .Y(n198)
         );
  NAND2xp33_ASAP7_75t_R U242 ( .A(in_reg[6]), .B(w_reg[6]), .Y(n196) );
  INVxp33_ASAP7_75t_R U243 ( .A(n196), .Y(n195) );
  MAJIxp5_ASAP7_75t_R U244 ( .A(n197), .B(n198), .C(n195), .Y(n244) );
  INVxp33_ASAP7_75t_R U245 ( .A(n244), .Y(n227) );
  NAND2xp33_ASAP7_75t_R U246 ( .A(in_reg[7]), .B(w_reg[6]), .Y(n245) );
  FAx1_ASAP7_75t_R U247 ( .A(n198), .B(n197), .CI(n196), .SN(n222) );
  NAND2xp33_ASAP7_75t_R U248 ( .A(in_reg[7]), .B(w_reg[5]), .Y(n224) );
  INVxp33_ASAP7_75t_R U249 ( .A(n199), .Y(n201) );
  MAJIxp5_ASAP7_75t_R U250 ( .A(n202), .B(n201), .C(n200), .Y(n211) );
  NAND2xp33_ASAP7_75t_R U251 ( .A(in_reg[6]), .B(w_reg[5]), .Y(n213) );
  INVxp33_ASAP7_75t_R U252 ( .A(n203), .Y(n205) );
  FAx1_ASAP7_75t_R U253 ( .A(n206), .B(n205), .CI(n204), .SN(n212) );
  MAJIxp5_ASAP7_75t_R U254 ( .A(n211), .B(n213), .C(n212), .Y(n223) );
  MAJIxp5_ASAP7_75t_R U255 ( .A(n222), .B(n224), .C(n223), .Y(n249) );
  INVxp33_ASAP7_75t_R U256 ( .A(n207), .Y(n209) );
  MAJx2_ASAP7_75t_R U257 ( .A(n210), .B(n209), .C(n208), .Y(n220) );
  NAND2xp33_ASAP7_75t_R U258 ( .A(in_reg[7]), .B(w_reg[4]), .Y(n219) );
  INVxp33_ASAP7_75t_R U259 ( .A(n211), .Y(n214) );
  FAx1_ASAP7_75t_R U260 ( .A(n214), .B(n213), .CI(n212), .SN(n215) );
  INVxp33_ASAP7_75t_R U261 ( .A(n215), .Y(n221) );
  MAJx2_ASAP7_75t_R U262 ( .A(n220), .B(n219), .C(n221), .Y(n260) );
  MAJIxp5_ASAP7_75t_R U263 ( .A(n218), .B(n217), .C(n216), .Y(n253) );
  FAx1_ASAP7_75t_R U264 ( .A(n221), .B(n220), .CI(n219), .SN(n251) );
  MAJIxp5_ASAP7_75t_R U265 ( .A(n253), .B(n250), .C(n251), .Y(n258) );
  INVxp33_ASAP7_75t_R U266 ( .A(n222), .Y(n225) );
  FAx1_ASAP7_75t_R U267 ( .A(n225), .B(n224), .CI(n223), .SN(n259) );
  MAJIxp5_ASAP7_75t_R U268 ( .A(n260), .B(n258), .C(n259), .Y(n248) );
  NAND2xp33_ASAP7_75t_R U269 ( .A(n249), .B(n248), .Y(n226) );
  MAJIxp5_ASAP7_75t_R U270 ( .A(n227), .B(n245), .C(n226), .Y(n228) );
  NAND2xp33_ASAP7_75t_R U271 ( .A(n243), .B(n228), .Y(n229) );
  NAND2xp33_ASAP7_75t_R U272 ( .A(n230), .B(n229), .Y(n232) );
  INVxp33_ASAP7_75t_R U273 ( .A(n231), .Y(n233) );
  NAND2xp33_ASAP7_75t_R U274 ( .A(n233), .B(n232), .Y(n124) );
  INVxp33_ASAP7_75t_R U275 ( .A(n265), .Y(n234) );
  XOR2xp5_ASAP7_75t_R U276 ( .A(n238), .B(n237), .Y(n120) );
  INVxp33_ASAP7_75t_R U277 ( .A(n239), .Y(n242) );
  FAx1_ASAP7_75t_R U278 ( .A(n242), .B(n241), .CI(n240), .SN(n141) );
  INVxp33_ASAP7_75t_R U279 ( .A(n243), .Y(n246) );
  FAx1_ASAP7_75t_R U280 ( .A(n246), .B(n245), .CI(n244), .SN(n247) );
  FAx1_ASAP7_75t_R U281 ( .A(n249), .B(n248), .CI(n247), .SN(n140) );
  INVxp33_ASAP7_75t_R U282 ( .A(n250), .Y(n252) );
  FAx1_ASAP7_75t_R U283 ( .A(n253), .B(n252), .CI(n251), .SN(n139) );
  INVxp33_ASAP7_75t_R U284 ( .A(n254), .Y(n255) );
  FAx1_ASAP7_75t_R U285 ( .A(n257), .B(n256), .CI(n255), .SN(n137) );
  FAx1_ASAP7_75t_R U286 ( .A(n260), .B(n259), .CI(n258), .SN(n122) );
  FAx1_ASAP7_75t_R U287 ( .A(n263), .B(n262), .CI(n261), .SN(n121) );
  OR2x2_ASAP7_75t_R U288 ( .A(n265), .B(n264), .Y(n119) );
endmodule

