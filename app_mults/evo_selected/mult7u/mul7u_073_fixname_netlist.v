/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Mon Sep  1 21:07:19 2025
/////////////////////////////////////////////////////////////


module mult_7x7_seq ( clk, in, w, out );
  input [6:0] in;
  input [6:0] w;
  output [13:0] out;
  input clk;
  wire   n131, n132, n133, n134, n135, n136, n137, n138, n139, n140, n141,
         n142, n143, n144, n145, n146, n147, n148, n149, n150, n151, n152,
         n153, n154, n155, n156, n157, n158, n159, n160, n161, n162, n163,
         n164, n165, n166, n167, n168, n169, n170, n171, n172, n173, n174,
         n175, n176, n177, n178, n179, n180, n181, n182, n183, n184, n185,
         n186, n187, n188, n189, n190, n191, n192, n193, n194, n195, n196,
         n197, n198, n199, n200, n201, n202, n203, n204, n205, n206, n207,
         n208, n209, n210, n211, n212, n213, n214, n215, n216, n217, n218,
         n219, n220, n221, n222, n223, n224, n225, n226, n227, n228, n229,
         n230, n231, n232, n233, n234, n235, n236, n237, n238, n239, n240,
         n241, n242, n243, n244, n245, n246, n247, n248, n249, n250, n251,
         n252, n253, n254, n255, n256, n257, n258, n259, n260, n261, n262,
         n263, n264, n265, n266, n267, n268, n269, n270, n271, n272, n273,
         n274, n275;
  wire   [6:0] in_reg;
  wire   [6:0] w_reg;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n147), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n146), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n145), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n144), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n143), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n142), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[0]  ( .D(n141), .CLK(clk), .QN(in_reg[0])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n140), .CLK(clk), .QN(w_reg[6]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n139), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n138), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n137), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n136), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n135), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n134), .CLK(clk), .QN(w_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n133), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n158), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n149), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n153), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n150), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n148), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n151), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n152), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n132), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n156), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[3]  ( .D(n157), .CLK(clk), .QN(out[3]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[2]  ( .D(n155), .CLK(clk), .QN(out[2]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[1]  ( .D(n154), .CLK(clk), .QN(out[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[0]  ( .D(n131), .CLK(clk), .QN(out[0]) );
  OAI21xp33_ASAP7_75t_R U161 ( .A1(n187), .A2(n186), .B(n185), .Y(n206) );
  AOI22xp33_ASAP7_75t_R U162 ( .A1(in_reg[6]), .A2(n207), .B1(w_reg[3]), .B2(
        n206), .Y(n243) );
  OAI21xp33_ASAP7_75t_R U163 ( .A1(n191), .A2(n190), .B(n155), .Y(n193) );
  AOI22xp33_ASAP7_75t_R U164 ( .A1(in_reg[4]), .A2(w_reg[0]), .B1(w_reg[3]), 
        .B2(in_reg[2]), .Y(n166) );
  AOI21xp33_ASAP7_75t_R U165 ( .A1(n163), .A2(n162), .B(n161), .Y(n165) );
  OAI21xp33_ASAP7_75t_R U166 ( .A1(n223), .A2(n224), .B(n154), .Y(n227) );
  OAI21xp33_ASAP7_75t_R U167 ( .A1(n221), .A2(n220), .B(n219), .Y(n231) );
  OAI21xp33_ASAP7_75t_R U168 ( .A1(n217), .A2(n216), .B(n157), .Y(n233) );
  OAI21xp33_ASAP7_75t_R U169 ( .A1(n247), .A2(n246), .B(in_reg[5]), .Y(n244)
         );
  OAI22xp33_ASAP7_75t_R U170 ( .A1(n254), .A2(n258), .B1(n253), .B2(n252), .Y(
        n261) );
  OAI21xp33_ASAP7_75t_R U171 ( .A1(n251), .A2(n250), .B(n256), .Y(n149) );
  INVxp33_ASAP7_75t_R U172 ( .A(in[5]), .Y(n146) );
  INVxp33_ASAP7_75t_R U173 ( .A(in[3]), .Y(n144) );
  INVxp33_ASAP7_75t_R U174 ( .A(in[2]), .Y(n143) );
  INVxp33_ASAP7_75t_R U175 ( .A(in[6]), .Y(n147) );
  INVxp33_ASAP7_75t_R U176 ( .A(in[0]), .Y(n141) );
  INVxp33_ASAP7_75t_R U177 ( .A(w[0]), .Y(n134) );
  INVxp33_ASAP7_75t_R U178 ( .A(w[1]), .Y(n135) );
  INVxp33_ASAP7_75t_R U179 ( .A(w[2]), .Y(n136) );
  INVxp33_ASAP7_75t_R U180 ( .A(w[3]), .Y(n137) );
  INVxp33_ASAP7_75t_R U181 ( .A(in[4]), .Y(n145) );
  INVxp33_ASAP7_75t_R U182 ( .A(w[5]), .Y(n139) );
  INVxp33_ASAP7_75t_R U183 ( .A(w[6]), .Y(n140) );
  INVxp33_ASAP7_75t_R U184 ( .A(in[1]), .Y(n142) );
  INVxp33_ASAP7_75t_R U185 ( .A(w[4]), .Y(n138) );
  NAND2xp33_ASAP7_75t_R U186 ( .A(in_reg[5]), .B(w_reg[5]), .Y(n132) );
  NAND3xp33_ASAP7_75t_R U187 ( .A(in_reg[6]), .B(in_reg[5]), .C(w_reg[1]), .Y(
        n186) );
  INVxp33_ASAP7_75t_R U188 ( .A(in_reg[5]), .Y(n183) );
  AOI32xp33_ASAP7_75t_R U189 ( .A1(in_reg[6]), .A2(n183), .A3(w_reg[1]), .B1(
        w_reg[2]), .B2(in_reg[5]), .Y(n163) );
  A2O1A1Ixp33_ASAP7_75t_R U190 ( .A1(in_reg[3]), .A2(w_reg[0]), .B(in_reg[4]), 
        .C(w_reg[2]), .Y(n162) );
  NOR2xp33_ASAP7_75t_R U191 ( .A(n163), .B(n162), .Y(n161) );
  NAND2xp33_ASAP7_75t_R U192 ( .A(in_reg[6]), .B(n161), .Y(n185) );
  A2O1A1Ixp33_ASAP7_75t_R U193 ( .A1(w_reg[2]), .A2(in_reg[6]), .B(n161), .C(
        n185), .Y(n159) );
  HAxp5_ASAP7_75t_R U194 ( .A(n186), .B(n159), .SN(n184) );
  NAND3xp33_ASAP7_75t_R U195 ( .A(n184), .B(in_reg[5]), .C(w_reg[3]), .Y(n160)
         );
  A2O1A1Ixp33_ASAP7_75t_R U196 ( .A1(w_reg[3]), .A2(in_reg[5]), .B(n184), .C(
        n160), .Y(n191) );
  NAND3xp33_ASAP7_75t_R U197 ( .A(in_reg[4]), .B(w_reg[3]), .C(n165), .Y(n169)
         );
  NAND2xp33_ASAP7_75t_R U198 ( .A(in_reg[4]), .B(w_reg[3]), .Y(n164) );
  HAxp5_ASAP7_75t_R U199 ( .A(n165), .B(n164), .SN(n175) );
  NAND4xp25_ASAP7_75t_R U200 ( .A(in_reg[4]), .B(w_reg[0]), .C(w_reg[3]), .D(
        in_reg[2]), .Y(n168) );
  INVxp33_ASAP7_75t_R U201 ( .A(n168), .Y(n167) );
  NOR2xp33_ASAP7_75t_R U202 ( .A(n167), .B(n166), .Y(n171) );
  NAND3xp33_ASAP7_75t_R U203 ( .A(in_reg[3]), .B(w_reg[3]), .C(n171), .Y(n170)
         );
  NAND2xp33_ASAP7_75t_R U204 ( .A(n168), .B(n170), .Y(n174) );
  NAND2xp33_ASAP7_75t_R U205 ( .A(n175), .B(n174), .Y(n173) );
  NAND2xp33_ASAP7_75t_R U206 ( .A(n169), .B(n173), .Y(n190) );
  NAND2xp33_ASAP7_75t_R U207 ( .A(n191), .B(n190), .Y(n155) );
  INVxp33_ASAP7_75t_R U208 ( .A(in_reg[3]), .Y(n218) );
  INVxp33_ASAP7_75t_R U209 ( .A(w_reg[4]), .Y(n242) );
  NOR2xp33_ASAP7_75t_R U210 ( .A(n218), .B(n242), .Y(n177) );
  OAI211xp5_ASAP7_75t_R U211 ( .A1(n175), .A2(n174), .B(n177), .C(n173), .Y(
        n156) );
  INVxp33_ASAP7_75t_R U212 ( .A(in_reg[2]), .Y(n222) );
  INVxp33_ASAP7_75t_R U213 ( .A(in_reg[1]), .Y(n226) );
  A2O1A1Ixp33_ASAP7_75t_R U214 ( .A1(w_reg[3]), .A2(in_reg[3]), .B(n171), .C(
        n170), .Y(n179) );
  MAJx2_ASAP7_75t_R U215 ( .A(n222), .B(n226), .C(n179), .Y(n172) );
  NOR2xp33_ASAP7_75t_R U216 ( .A(n172), .B(n242), .Y(n194) );
  OA21x2_ASAP7_75t_R U217 ( .A1(n175), .A2(n174), .B(n173), .Y(n176) );
  OA21x2_ASAP7_75t_R U218 ( .A1(n177), .A2(n176), .B(n156), .Y(n195) );
  HAxp5_ASAP7_75t_R U219 ( .A(n194), .B(n195), .SN(n204) );
  NAND3xp33_ASAP7_75t_R U220 ( .A(n204), .B(w_reg[5]), .C(in_reg[2]), .Y(n178)
         );
  A2O1A1Ixp33_ASAP7_75t_R U221 ( .A1(in_reg[2]), .A2(w_reg[5]), .B(n204), .C(
        n178), .Y(n223) );
  INVxp33_ASAP7_75t_R U222 ( .A(w_reg[5]), .Y(n252) );
  AOI221xp5_ASAP7_75t_R U223 ( .A1(in_reg[2]), .A2(in_reg[1]), .B1(n222), .B2(
        n226), .C(n242), .Y(n180) );
  HAxp5_ASAP7_75t_R U224 ( .A(n180), .B(n179), .SN(n181) );
  INVxp33_ASAP7_75t_R U225 ( .A(n181), .Y(n225) );
  NOR3xp33_ASAP7_75t_R U226 ( .A(n252), .B(n226), .C(n225), .Y(n224) );
  NAND2xp33_ASAP7_75t_R U227 ( .A(n223), .B(n224), .Y(n154) );
  INVxp33_ASAP7_75t_R U228 ( .A(w_reg[3]), .Y(n182) );
  OAI31xp33_ASAP7_75t_R U229 ( .A1(n184), .A2(n183), .A3(n182), .B(n155), .Y(
        n207) );
  NAND2xp33_ASAP7_75t_R U230 ( .A(in_reg[6]), .B(w_reg[3]), .Y(n188) );
  INVxp33_ASAP7_75t_R U231 ( .A(w_reg[2]), .Y(n187) );
  FAx1_ASAP7_75t_R U232 ( .A(n207), .B(n188), .CI(n206), .SN(n247) );
  NAND3xp33_ASAP7_75t_R U233 ( .A(in_reg[5]), .B(n247), .C(w_reg[4]), .Y(n211)
         );
  A2O1A1Ixp33_ASAP7_75t_R U234 ( .A1(in_reg[5]), .A2(w_reg[4]), .B(n247), .C(
        n211), .Y(n208) );
  INVxp33_ASAP7_75t_R U235 ( .A(in_reg[4]), .Y(n215) );
  NOR2xp33_ASAP7_75t_R U236 ( .A(n215), .B(n242), .Y(n189) );
  OAI211xp5_ASAP7_75t_R U237 ( .A1(n191), .A2(n190), .B(n189), .C(n155), .Y(
        n198) );
  INVxp33_ASAP7_75t_R U238 ( .A(n198), .Y(n192) );
  O2A1O1Ixp33_ASAP7_75t_R U239 ( .A1(n242), .A2(n215), .B(n193), .C(n192), .Y(
        n201) );
  NAND2xp33_ASAP7_75t_R U240 ( .A(n195), .B(n194), .Y(n196) );
  NAND2xp33_ASAP7_75t_R U241 ( .A(n156), .B(n196), .Y(n200) );
  NAND2xp33_ASAP7_75t_R U242 ( .A(n201), .B(n200), .Y(n197) );
  NAND2xp33_ASAP7_75t_R U243 ( .A(n198), .B(n197), .Y(n246) );
  XOR2xp5_ASAP7_75t_R U244 ( .A(n208), .B(n246), .Y(n214) );
  NAND3xp33_ASAP7_75t_R U245 ( .A(n214), .B(w_reg[5]), .C(in_reg[4]), .Y(n199)
         );
  A2O1A1Ixp33_ASAP7_75t_R U246 ( .A1(in_reg[4]), .A2(w_reg[5]), .B(n214), .C(
        n199), .Y(n217) );
  XOR2xp5_ASAP7_75t_R U247 ( .A(n201), .B(n200), .Y(n203) );
  NAND3xp33_ASAP7_75t_R U248 ( .A(w_reg[5]), .B(in_reg[3]), .C(n203), .Y(n205)
         );
  NAND2xp33_ASAP7_75t_R U249 ( .A(w_reg[5]), .B(in_reg[3]), .Y(n202) );
  HAxp5_ASAP7_75t_R U250 ( .A(n203), .B(n202), .SN(n221) );
  OAI31xp33_ASAP7_75t_R U251 ( .A1(n222), .A2(n252), .A3(n204), .B(n154), .Y(
        n220) );
  NAND2xp33_ASAP7_75t_R U252 ( .A(n221), .B(n220), .Y(n219) );
  NAND2xp33_ASAP7_75t_R U253 ( .A(n205), .B(n219), .Y(n216) );
  NAND2xp33_ASAP7_75t_R U254 ( .A(n217), .B(n216), .Y(n157) );
  INVxp33_ASAP7_75t_R U255 ( .A(n208), .Y(n209) );
  NAND2xp33_ASAP7_75t_R U256 ( .A(n209), .B(n246), .Y(n210) );
  NAND2xp33_ASAP7_75t_R U257 ( .A(n211), .B(n210), .Y(n213) );
  NAND2xp33_ASAP7_75t_R U258 ( .A(in_reg[6]), .B(w_reg[4]), .Y(n212) );
  FAx1_ASAP7_75t_R U259 ( .A(n243), .B(n213), .CI(n212), .SN(n241) );
  OAI31xp33_ASAP7_75t_R U260 ( .A1(n215), .A2(n252), .A3(n214), .B(n157), .Y(
        n239) );
  FAx1_ASAP7_75t_R U261 ( .A(n132), .B(n241), .CI(n239), .SN(n237) );
  INVxp33_ASAP7_75t_R U262 ( .A(w_reg[6]), .Y(n259) );
  NOR3xp33_ASAP7_75t_R U263 ( .A(n237), .B(n215), .C(n259), .Y(n238) );
  NOR3xp33_ASAP7_75t_R U264 ( .A(n259), .B(n218), .C(n233), .Y(n235) );
  NOR3xp33_ASAP7_75t_R U265 ( .A(n259), .B(n222), .C(n231), .Y(n232) );
  NOR3xp33_ASAP7_75t_R U266 ( .A(n259), .B(n226), .C(n227), .Y(n229) );
  O2A1O1Ixp33_ASAP7_75t_R U267 ( .A1(n226), .A2(n252), .B(n225), .C(n224), .Y(
        n266) );
  NAND3xp33_ASAP7_75t_R U268 ( .A(w_reg[6]), .B(in_reg[0]), .C(n266), .Y(n269)
         );
  NAND2xp33_ASAP7_75t_R U269 ( .A(w_reg[6]), .B(in_reg[1]), .Y(n228) );
  HAxp5_ASAP7_75t_R U270 ( .A(n228), .B(n227), .SN(n268) );
  NOR2xp33_ASAP7_75t_R U271 ( .A(n269), .B(n268), .Y(n267) );
  NOR2xp33_ASAP7_75t_R U272 ( .A(n229), .B(n267), .Y(n275) );
  NAND2xp33_ASAP7_75t_R U273 ( .A(w_reg[6]), .B(in_reg[2]), .Y(n230) );
  HAxp5_ASAP7_75t_R U274 ( .A(n231), .B(n230), .SN(n274) );
  NOR2xp33_ASAP7_75t_R U275 ( .A(n275), .B(n274), .Y(n273) );
  NOR2xp33_ASAP7_75t_R U276 ( .A(n232), .B(n273), .Y(n272) );
  NAND2xp33_ASAP7_75t_R U277 ( .A(w_reg[6]), .B(in_reg[3]), .Y(n234) );
  HAxp5_ASAP7_75t_R U278 ( .A(n234), .B(n233), .SN(n271) );
  NOR2xp33_ASAP7_75t_R U279 ( .A(n272), .B(n271), .Y(n270) );
  NOR2xp33_ASAP7_75t_R U280 ( .A(n235), .B(n270), .Y(n265) );
  NAND2xp33_ASAP7_75t_R U281 ( .A(w_reg[6]), .B(in_reg[4]), .Y(n236) );
  HAxp5_ASAP7_75t_R U282 ( .A(n237), .B(n236), .SN(n264) );
  NOR2xp33_ASAP7_75t_R U283 ( .A(n265), .B(n264), .Y(n263) );
  NOR2xp33_ASAP7_75t_R U284 ( .A(n238), .B(n263), .Y(n131) );
  INVxp33_ASAP7_75t_R U285 ( .A(n239), .Y(n240) );
  MAJx2_ASAP7_75t_R U286 ( .A(n132), .B(n241), .C(n240), .Y(n254) );
  INVxp33_ASAP7_75t_R U287 ( .A(in_reg[6]), .Y(n258) );
  O2A1O1Ixp33_ASAP7_75t_R U288 ( .A1(n258), .A2(n244), .B(n243), .C(n242), .Y(
        n245) );
  AOI31xp33_ASAP7_75t_R U289 ( .A1(in_reg[6]), .A2(n247), .A3(n246), .B(n245), 
        .Y(n253) );
  NAND2xp33_ASAP7_75t_R U290 ( .A(w_reg[5]), .B(in_reg[6]), .Y(n248) );
  FAx1_ASAP7_75t_R U291 ( .A(n254), .B(n253), .CI(n248), .SN(n255) );
  NAND2xp33_ASAP7_75t_R U292 ( .A(w_reg[6]), .B(in_reg[5]), .Y(n249) );
  HAxp5_ASAP7_75t_R U293 ( .A(n255), .B(n249), .SN(n251) );
  INVxp33_ASAP7_75t_R U294 ( .A(n131), .Y(n250) );
  NAND2xp33_ASAP7_75t_R U295 ( .A(n251), .B(n250), .Y(n256) );
  NAND3xp33_ASAP7_75t_R U296 ( .A(w_reg[6]), .B(in_reg[5]), .C(n255), .Y(n257)
         );
  NAND2xp33_ASAP7_75t_R U297 ( .A(n257), .B(n256), .Y(n260) );
  AOI22xp33_ASAP7_75t_R U298 ( .A1(w_reg[6]), .A2(n261), .B1(in_reg[6]), .B2(
        n260), .Y(n133) );
  NOR2xp33_ASAP7_75t_R U299 ( .A(n259), .B(n258), .Y(n262) );
  FAx1_ASAP7_75t_R U300 ( .A(n262), .B(n261), .CI(n260), .SN(n158) );
  AO21x1_ASAP7_75t_R U301 ( .A1(n265), .A2(n264), .B(n263), .Y(n153) );
  A2O1A1Ixp33_ASAP7_75t_R U302 ( .A1(in_reg[0]), .A2(w_reg[6]), .B(n266), .C(
        n269), .Y(n152) );
  AO21x1_ASAP7_75t_R U303 ( .A1(n269), .A2(n268), .B(n267), .Y(n151) );
  AO21x1_ASAP7_75t_R U304 ( .A1(n272), .A2(n271), .B(n270), .Y(n150) );
  AO21x1_ASAP7_75t_R U305 ( .A1(n275), .A2(n274), .B(n273), .Y(n148) );
endmodule

